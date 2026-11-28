# KYA proof of concept: "Authorised ≠ Safe"

Round 1 feasibility proof for **Perfios × IIT Bombay Techfest 2026, Agentic AI in BFSI, Problem 2: Know Your Agent**.

> **Read this first.** This repository is a small proof of concept. It runs on **toy synthetic data**
> produced by simple timing simulators. It reports **no accuracy, F1, AUC or cost results**, and nothing
> here should be read as evidence of real-world detection performance. Real LLM-agent sessions, real
> human sessions and all evaluation belong to Round 2.

## What it demonstrates

| Idea from the abstract | Status in this repo |
|---|---|
| `score(session_json)` returning actor class, Trust Score (0-100), action, ranked reason codes, latency | Implemented (`kya/scorer.py`) |
| Deterministic signed-mandate verifier (Ed25519; signature, expiry, amount cap, category, agent binding) | Implemented (`kya/mandate.py`), unit-tested |
| Mandate scoped by **category, not payee**, so payee redirection stays within the mandate | Implemented and tested |
| Actor classifier feeding an intent-risk model (agent status is context, not a fraud label) | Implemented on toy data (`kya/models.py`) |
| Isotonic calibration, then **expected-cost action selection** under the official cost matrix | Implemented (`kya/decision.py`), unit-tested |
| **Policy floor**: `allow` is removed from the candidate set for agent sessions with an invalid/missing mandate, and on scoring failure | Implemented; tested over a grid and 20,000 random inputs |
| Fail-safe on malformed input (step-up, never allow) | Implemented, tested |
| Reason codes on every response | Implemented (rule-derived), tested |

## What is NOT here yet (planned for Round 2)

- Real LLM-agent sessions (local quantised models via llama.cpp), real human sessions from consenting volunteers, hard-mode agents.
- FastAPI mock bank with a web front end (the generator only simulates the event logs).
- LightGBM (used automatically if installed), TreeSHAP-based reason codes (the PoC uses rule-derived codes), about 40 features (the PoC has 17).
- PaySim-based amount/type distributions (not used yet; licence to be confirmed before use).
- The held-out unseen-framework evaluation, baselines, ablations, fairness breakdown and latency study on the target laptop.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v                # 20 tests
python scripts/train.py                                # trains on the toy dataset (prints sizes only)
python scripts/demo.py                                 # human / legitimate agent / within-mandate attack
python scripts/bench_latency.py                        # p50/p95 of score() on YOUR machine
```

## Input schema (documented, may be extended)

`score()` takes a time-ordered JSON list of events:

```json
{"session_id": "s1", "user_id": "user001", "ts_ms": 1700000000000,
 "type": "page_view | click | keystroke | form_submit | api_call | transaction",
 "client": {"ua": "...", "headless": false, "agent_id": "optional", "input_mode": "typed | paste"},
 "amount": 1200.0, "payee": "payee_1_2", "new_payee": false, "category": "groceries",
 "mandate": {"payload": {"principal": "...", "agent_id": "...", "issuer": "...",
                         "expiry_ms": 0, "amount_cap": 0.0, "categories": ["..."]},
             "signature": "<base64 Ed25519>"}}
```

The last four fields (and `mandate`) appear on `transaction` events. Principal history (known payees,
usual amounts and categories) is held by the bank and passed to `Scorer(...)`, not sent in the session.

## Output

`actor_class`, `actor_probs`, `trust_score` (0-100, higher is safer), `p_malicious`, `action`
(`allow | step-up | hold | block`), `mandate` (checked / valid / violations), ranked `reason_codes`
(code + plain-language text) and `latency_ms`.

## Cost matrix used (the brief's default)

| Actual \ Action | allow | step-up | hold | block |
|---|---|---|---|---|
| Legitimate | ₹0 | ₹20 | ₹150 | ₹500 |
| Fraudulent / compromised | 100% of amount | 30% | 10% | ₹0 |

## Why the toy numbers look extreme

On this toy data the classes are almost perfectly separable by construction, so predicted probabilities
sit near 0 or 1. That is an artefact of the simulator, not a result.

## Data and ethics

No real customer or personal data is used or stored. All sessions are simulated. Real human sessions
in Round 2 will come only from team members and volunteers with written consent, as engineered
features (timing and counts), never raw keystrokes, credentials or form contents.

## Layout

```
kya/          mandate.py  features.py  generator.py  models.py  decision.py  scorer.py
scripts/      train.py  demo.py  bench_latency.py
tests/        test_mandate.py  test_decision.py  test_scorer.py
```

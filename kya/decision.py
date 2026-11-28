"""Expected-cost action selection under the brief's default cost matrix.

Legitimate session cost (INR):  allow 0, step-up 20, hold 150, block 500.
Malicious session cost:         allow 100% of amount, step-up 30%, hold 10%, block 0.

Structural safety rule (policy floor): when `no_auto_approve` is True, "allow" is
removed from the candidate set BEFORE minimisation, so no input can produce it.
"""
from typing import Dict, Tuple

ACTIONS = ("allow", "step-up", "hold", "block")
LEGIT_COST = {"allow": 0.0, "step-up": 20.0, "hold": 150.0, "block": 500.0}
MAL_FRACTION = {"allow": 1.0, "step-up": 0.30, "hold": 0.10, "block": 0.0}


def expected_costs(p_malicious: float, amount: float) -> Dict[str, float]:
    p = min(max(float(p_malicious), 0.0), 1.0)
    amt = max(float(amount), 0.0)
    return {a: p * MAL_FRACTION[a] * amt + (1.0 - p) * LEGIT_COST[a] for a in ACTIONS}


def choose_action(p_malicious: float, amount: float, no_auto_approve: bool) -> Tuple[str, Dict[str, float]]:
    costs = expected_costs(p_malicious, amount)
    candidates = [a for a in ACTIONS if not (no_auto_approve and a == "allow")]
    best = min(candidates, key=lambda a: (costs[a], ACTIONS.index(a)))  # ties -> less friction
    return best, costs

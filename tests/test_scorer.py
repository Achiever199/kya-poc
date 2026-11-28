import json, os, random, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kya.generator import ISSUER_PUBKEYS, make_dataset, make_session
from kya.mandate import verify_mandate
from kya.models import load, train
from kya.scorer import Scorer

_P, _DATA = make_dataset(seed=0, mix=[("human_legit", 80), ("bot_malicious", 60), ("llm_legit", 90),
                                       ("llm_overreach", 40), ("llm_redirect", 70)])
_MODELS = train(_DATA, _P, ISSUER_PUBKEYS, seed=0)
SC = Scorer(_MODELS, _P, ISSUER_PUBKEYS)
KEYS = {"actor_class", "trust_score", "action", "reason_codes", "latency_ms"}


class ScorerTests(unittest.TestCase):
    def test_output_contract_and_reason_codes_on_every_session(self):
        for events, _ in _DATA[:150]:
            out = SC.score(json.dumps(events))
            self.assertTrue(KEYS <= set(out))
            self.assertTrue(0 <= out["trust_score"] <= 100)
            self.assertIn(out["action"], ("allow", "step-up", "hold", "block"))
            self.assertGreaterEqual(len(out["reason_codes"]), 1)      # 100% reason-code coverage
            self.assertGreaterEqual(out["latency_ms"], 0)
            json.dumps(out)                                              # output must be JSON-serialisable

    def test_malformed_input_fails_safe_never_allow(self):
        for bad in ("", "not json", "[]", "{}", "[{}]", "[1,2]", '[{"ts_ms": 1}]', None, 42):
            out = SC.score(bad)
            self.assertEqual(out["action"], "step-up")
            self.assertEqual(out["reason_codes"][0]["code"], "SCORING_ERROR")

    def test_agent_with_invalid_mandate_never_allowed(self):
        rng, nrng = random.Random(7), np.random.default_rng(7)
        for i in range(60):
            ev, _ = make_session("llm_legit", _P, rng, nrng, 5000 + i)
            for e in ev:                                             # strip mandates -> invalid for an agent
                e.pop("mandate", None)
            self.assertNotEqual(SC.score(ev)["action"], "allow")

    def test_within_mandate_attack_passes_the_verifier(self):
        """The premise: the redirect attack is invisible to a mandate-only check."""
        rng, nrng = random.Random(3), np.random.default_rng(3)
        for i in range(40):
            ev, truth = make_session("llm_redirect", _P, rng, nrng, 7000 + i)
            txn = [e for e in ev if e["type"] == "transaction"][-1]
            res = verify_mandate(txn["mandate"], txn, txn["ts_ms"], ISSUER_PUBKEYS, ev[0]["client"]["agent_id"])
            self.assertTrue(truth["malicious"]); self.assertTrue(res.valid)

    def test_unsorted_events_are_handled(self):
        ev, _ = _DATA[0]
        shuffled = list(reversed(ev))
        self.assertEqual(SC.score(ev)["actor_class"], SC.score(shuffled)["actor_class"])


if __name__ == "__main__":
    unittest.main()
